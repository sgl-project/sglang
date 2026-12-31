"""MXFP8 (fp8 e4m3 + E8M0 group-32 scales) PLE table of Qwen4-Exp.

Covers compressed-tensors MXFP8 embedding method selection, the dequantizing
lookup through ``VocabParallelEmbedding`` (single rank and a TP shard that
masks foreign rows), unsupported quantized table wrappers, and the checkpoint
loader copying `shard_N.weight` / `shard_N.weight_scale` rows into the right
local rows.
"""

import contextlib
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn
from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

from sglang.srt.layers import vocab_parallel_embedding as vpe
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors_mxfp8_embedding import (
    CompressedTensorsMxfp8EmbeddingMethod,
    is_mxfp8_embedding_weight,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
    MXFP8_GROUP_SIZE,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpNGramEmbedding,
    _uses_scalar_ple_weight_scale,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
DIM = 64


def _weights(
    type_=QuantizationType.FLOAT,
    num_bits=8,
    group_size=32,
    strategy=QuantizationStrategy.GROUP,
    symmetric=True,
    dynamic=False,
    scale_dtype=torch.uint8,
):
    return types.SimpleNamespace(
        type=type_,
        num_bits=num_bits,
        group_size=group_size,
        strategy=strategy,
        symmetric=symmetric,
        dynamic=dynamic,
        scale_dtype=scale_dtype,
    )


def _ct_config(
    prefix=PREFIX,
    quant_format="mxfp8-quantized",
    group_format=None,
    ignore=(),
    **weight_kwargs,
):
    return CompressedTensorsConfig(
        target_scheme_map={
            prefix: {
                "weights": _weights(**weight_kwargs),
                "format": group_format,
            }
        },
        ignore=list(ignore),
        quant_format=quant_format,
        sparsity_scheme_map={},
        sparsity_ignore_list=[],
    )


def _tp_embedding(vocab, tp_rank=0, tp_size=1, dim=DIM, quant_config=None):
    group = types.SimpleNamespace(tp_rank=tp_rank, tp_size=tp_size)
    if quant_config is None:
        quant_config = _ct_config()
    with (
        mock.patch.object(vpe, "get_parallel", return_value=group),
        mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
    ):
        return VocabParallelEmbedding(
            vocab,
            dim,
            params_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            padding_size=1,
            quant_config=quant_config,
            prefix=PREFIX,
        )


def _embed_local_shard(emb, ids, tp_rank=0, tp_size=1):
    group = types.SimpleNamespace(tp_rank=tp_rank, tp_size=tp_size, tp_group=None)
    with (
        mock.patch.object(vpe, "get_parallel", return_value=group),
        mock.patch.object(
            vpe, "use_symmetric_memory", lambda *a, **k: contextlib.nullcontext()
        ),
        mock.patch.object(vpe, "is_allocation_symmetric", return_value=False),
    ):
        return emb._embed_local_shard(ids)


def _random_table(rows, dim=DIM):
    values = (torch.randn(rows, dim) * 4).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 135, (rows, dim // MXFP8_GROUP_SIZE), dtype=torch.uint8)
    return values, scales


def _dequant_reference(values, scales):
    grouped = values.float().reshape(values.shape[0], -1, MXFP8_GROUP_SIZE)
    factor = torch.pow(2.0, scales.float() - 127).unsqueeze(-1)
    return (grouped * factor).reshape(values.shape)


class TestMxfp8EmbeddingSelection(CustomTestCase):
    def test_group32_fp8_target_selects_embedding_method(self):
        config = _ct_config()
        layer = mock.Mock(spec=VocabParallelEmbedding)
        method = config.get_quant_method(layer, PREFIX)
        self.assertIsInstance(method, CompressedTensorsMxfp8EmbeddingMethod)

    def test_group32_fp8_without_scale_dtype_is_mxfp8(self):
        config = _ct_config(scale_dtype=None)
        layer = mock.Mock(spec=VocabParallelEmbedding)
        self.assertIsInstance(
            config.get_quant_method(layer, PREFIX),
            CompressedTensorsMxfp8EmbeddingMethod,
        )

    def test_group_format_wins_over_mixed_precision_top_level(self):
        layer = mock.Mock(spec=VocabParallelEmbedding)
        mixed = _ct_config(
            quant_format="mixed-precision", group_format="mxfp8-quantized"
        )
        self.assertIsInstance(
            mixed.get_quant_method(layer, PREFIX),
            CompressedTensorsMxfp8EmbeddingMethod,
        )
        mixed_fp8 = _ct_config(
            quant_format="mixed-precision", group_format="float-quantized"
        )
        self.assertIsNone(mixed_fp8.get_quant_method(layer, PREFIX))

    def test_other_group_size_is_not_mxfp8(self):
        self.assertFalse(
            is_mxfp8_embedding_weight(_weights(group_size=128), "mxfp8-quantized")
        )
        config = _ct_config(group_size=128)
        layer = mock.Mock(spec=VocabParallelEmbedding)
        self.assertIsNone(config.get_quant_method(layer, PREFIX))

    def test_other_bits_or_type_is_not_mxfp8(self):
        self.assertFalse(
            is_mxfp8_embedding_weight(_weights(num_bits=4), "mxfp8-quantized")
        )
        self.assertFalse(
            is_mxfp8_embedding_weight(
                _weights(type_=QuantizationType.INT), "mxfp8-quantized"
            )
        )
        self.assertFalse(is_mxfp8_embedding_weight(None, "mxfp8-quantized"))
        for kwargs in ({"num_bits": 4}, {"type_": QuantizationType.INT}):
            config = _ct_config(**kwargs)
            layer = mock.Mock(spec=VocabParallelEmbedding)
            self.assertIsNone(config.get_quant_method(layer, PREFIX))

    def test_grouped_fp8_with_float_scales_is_not_mxfp8(self):
        # Ordinary grouped FP8 has the same type/group size but floating-point
        # scales, so decoding it as UE8M0 would corrupt the table.
        for quant_format, scale_dtype in (
            ("float-quantized", torch.float32),
            ("mxfp8-quantized", torch.float32),
        ):
            with self.subTest(quant_format=quant_format, scale_dtype=scale_dtype):
                self.assertFalse(
                    is_mxfp8_embedding_weight(
                        _weights(scale_dtype=scale_dtype), quant_format
                    )
                )
                config = _ct_config(quant_format=quant_format, scale_dtype=scale_dtype)
                layer = mock.Mock(spec=VocabParallelEmbedding)
                self.assertIsNone(config.get_quant_method(layer, PREFIX))

    def test_non_group_or_asymmetric_mxfp8_weights_are_not_mxfp8(self):
        for kwargs in (
            {"strategy": QuantizationStrategy.CHANNEL},
            {"symmetric": False},
            {"dynamic": True},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(
                    is_mxfp8_embedding_weight(_weights(**kwargs), "mxfp8-quantized")
                )
                config = _ct_config(**kwargs)
                layer = mock.Mock(spec=VocabParallelEmbedding)
                self.assertIsNone(config.get_quant_method(layer, PREFIX))

    def test_untargeted_prefix_is_not_mxfp8(self):
        config = _ct_config(prefix="other.prefix")
        layer = mock.Mock(spec=VocabParallelEmbedding)
        self.assertIsNone(config.get_quant_method(layer, PREFIX))

    def test_ignored_target_is_not_mxfp8(self):
        config = _ct_config(ignore=[PREFIX])
        layer = mock.Mock(spec=VocabParallelEmbedding)
        self.assertIsNone(config.get_quant_method(layer, PREFIX))


class TestMxfp8Embedding(CustomTestCase):
    def test_hicache_engram_rejected_without_quantized_rows(self):
        config = types.SimpleNamespace(
            ngram_size=2,
            heads_per_ngram=1,
            vocab_size=16,
            ngram_vocab_size_base=16,
            make_ngram_vocab_size_divisible_by=1,
            eos_token_id=0,
            ple_embedding_dtype="bfloat16",
            ple_offload_embedding=False,
        )
        memory = types.SimpleNamespace(enable_hi_engram=True, hi_engram_config=None)
        group = types.SimpleNamespace(
            tp_rank=0, tp_size=1, attn_dp_size=1, tp_group=None
        )
        create_storage = mock.Mock()
        with (
            mock.patch("sglang.srt.models.qwen4_exp.get_memory", return_value=memory),
            mock.patch(
                "sglang.srt.mem_cache.engram.embedding.get_memory",
                return_value=memory,
            ),
            mock.patch.object(vpe, "get_parallel", return_value=group),
            mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
            mock.patch(
                "sglang.srt.mem_cache.engram.embedding.create_storage",
                create_storage,
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp._use_attn_tp_ngram", return_value=False
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp.is_dp_attention_enabled",
                return_value=False,
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "HiCache Engram requires an uncompressed row tensor"
            ):
                Qwen4ExpNGramEmbedding(
                    config,
                    embedding_dim=DIM,
                    quant_config=_ct_config(),
                    prefix=PREFIX.removesuffix(".ngram_embedding"),
                )
        create_storage.assert_not_called()

    def test_host_offload_rejects_quantized_table(self):
        config = types.SimpleNamespace(
            ngram_size=2,
            heads_per_ngram=1,
            vocab_size=16,
            ngram_vocab_size_base=16,
            make_ngram_vocab_size_divisible_by=1,
            eos_token_id=0,
            ple_embedding_dtype="bfloat16",
            ple_offload_embedding=True,
        )
        memory = types.SimpleNamespace(enable_hi_engram=False)
        group = types.SimpleNamespace(
            tp_rank=0, tp_size=1, attn_dp_size=1, tp_group=None
        )
        with (
            mock.patch("sglang.srt.models.qwen4_exp.get_memory", return_value=memory),
            mock.patch.object(vpe, "get_parallel", return_value=group),
            mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
            mock.patch(
                "sglang.srt.models.qwen4_exp._use_attn_tp_ngram", return_value=False
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp.is_dp_attention_enabled",
                return_value=False,
            ),
        ):
            with self.assertRaisesRegex(
                NotImplementedError,
                "PLE embedding offload requires an unquantized embedding table",
            ):
                Qwen4ExpNGramEmbedding(
                    config,
                    embedding_dim=DIM,
                    quant_config=_ct_config(),
                    prefix=PREFIX.removesuffix(".ngram_embedding"),
                )

    def test_other_quantized_embedding_does_not_add_scalar_scale(self):
        config = types.SimpleNamespace(
            ngram_size=2,
            heads_per_ngram=1,
            vocab_size=16,
            ngram_vocab_size_base=16,
            make_ngram_vocab_size_divisible_by=1,
            eos_token_id=0,
            ple_embedding_dtype="bfloat16",
            ple_offload_embedding=False,
        )
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {PREFIX: {"quant_algo": "NVFP4", "group_size": 16}},
                "packed_modules_mapping": {},
            }
        )
        memory = types.SimpleNamespace(enable_hi_engram=False)
        group = types.SimpleNamespace(
            tp_rank=0, tp_size=1, attn_dp_size=1, tp_group=None
        )
        with (
            mock.patch("sglang.srt.models.qwen4_exp.get_memory", return_value=memory),
            mock.patch.object(vpe, "get_parallel", return_value=group),
            mock.patch.object(vpe, "_resolve_linear_group", return_value=None),
            mock.patch(
                "sglang.srt.models.qwen4_exp._use_attn_tp_ngram", return_value=False
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp.is_dp_attention_enabled",
                return_value=False,
            ),
        ):
            ple = Qwen4ExpNGramEmbedding(
                config,
                embedding_dim=DIM,
                quant_config=quant_config,
                prefix=PREFIX.removesuffix(".ngram_embedding"),
            )
        embedding = ple.ngram_embedding
        self.assertFalse(_uses_scalar_ple_weight_scale(embedding.quant_method))
        self.assertEqual(embedding.weight_scale.shape[1], DIM // 16)
        self.assertGreater(embedding.weight_scale.shape[0], 1)

    def test_scale_parameter_defaults_to_unit_scale(self):
        emb = _tp_embedding(8)
        self.assertIsInstance(emb.quant_method, CompressedTensorsMxfp8EmbeddingMethod)
        self.assertEqual(emb.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(emb.weight_scale.dtype, torch.uint8)
        self.assertEqual(tuple(emb.weight_scale.shape), (8, DIM // MXFP8_GROUP_SIZE))
        self.assertTrue(bool((emb.weight_scale == 127).all()))

    def test_dim_must_be_a_multiple_of_the_group(self):
        with self.assertRaisesRegex(ValueError, "MXFP8 embedding dimension"):
            _tp_embedding(8, dim=48)

    def test_lookup_matches_dequantized_reference(self):
        torch.manual_seed(0)
        emb = _tp_embedding(16)
        values, scales = _random_table(16)
        emb.weight.data.copy_(values)
        emb.weight_scale.data.copy_(scales)
        ids = torch.tensor([[0, 5, 15], [3, 3, 9]])
        out = _embed_local_shard(emb, ids)
        self.assertEqual(out.dtype, torch.bfloat16)
        expected = _dequant_reference(values, scales)[ids].to(torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))

    def test_tp_shard_zeroes_rows_owned_by_other_ranks(self):
        torch.manual_seed(1)
        emb = _tp_embedding(16, tp_rank=1, tp_size=2)
        self.assertEqual(emb.shard_indices.org_vocab_start_index, 8)
        values, scales = _random_table(8)
        emb.weight.data.copy_(values)
        emb.weight_scale.data.copy_(scales)
        ids = torch.tensor([1, 8, 15])
        out = _embed_local_shard(emb, ids, tp_rank=1, tp_size=2)
        reference = _dequant_reference(values, scales).to(torch.bfloat16)
        self.assertTrue(bool((out[0] == 0).all()))
        self.assertTrue(torch.equal(out[1], reference[0]))
        self.assertTrue(torch.equal(out[2], reference[7]))


class _PleModule(Qwen4ExpNGramEmbedding):
    """A Qwen4ExpNGramEmbedding built without the runtime-heavy real __init__.

    The real constructor needs the sglang runtime (parallel group, memory
    config); load_weights only reaches ``.ngram_embedding`` on a PLE module,
    so the stub's constructor carries just that.
    """

    def __init__(self, ngram_embedding):
        nn.Module.__init__(self)
        self.ngram_embedding = ngram_embedding


class _LoaderHarness(nn.Module):
    """The slice of Qwen4ExpForConditionalGeneration that load_weights touches."""

    load_weights = Qwen4ExpForConditionalGeneration.load_weights
    is_unused_checkpoint_weight = staticmethod(
        Qwen4ExpForConditionalGeneration.is_unused_checkpoint_weight
    )

    def __init__(self, embedding, num_sync_shards):
        super().__init__()
        self.ple = _PleModule(embedding)
        self.config = types.SimpleNamespace(
            num_experts=None,
            tie_word_embeddings=False,
            encoder_only=False,
            split_ngram_parts=num_sync_shards,
        )
        self.language_model_only = False
        self.num_fused_shared_experts = 0
        self.start_layer = 0
        self.end_layer = 1000
        self.pp_group = types.SimpleNamespace(is_last_rank=True)
        # A generative model's pooler is never a JointSchemaPooler, so the
        # joint-head tail of load_weights must be skipped.
        self.pooler = None

    def named_modules(self, *args, **kwargs):
        return iter([("model.layers.1.ple.ple_embedding", self.ple)])

    def _load_qwen4_exp_ple_buffer(self, *args):
        return False


class TestMxfp8ShardLoader(CustomTestCase):
    def _load(self, harness, shard, values, scales):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}"
        return harness.load_weights(
            [(f"{name}.weight", values), (f"{name}.weight_scale", scales)]
        )

    def test_shards_land_in_their_rows_with_their_scales(self):
        torch.manual_seed(2)
        vocab, num_shards = 16, 4
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab), num_shards)
        rows = vocab // num_shards
        loaded = set()
        # Out of order: row placement must come from the shard index.
        for shard in (2, 0, 3, 1):
            rows_slice = slice(shard * rows, (shard + 1) * rows)
            loaded |= self._load(harness, shard, values[rows_slice], scales[rows_slice])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(emb.weight.data.view(torch.uint8), values.view(torch.uint8))
        )
        self.assertTrue(torch.equal(emb.weight_scale, scales))
        self.assertEqual(
            loaded,
            {f"{PREFIX}.weight", f"{PREFIX}.weight_scale"},
        )

    def test_scale_shards_do_not_trigger_the_fp8_downcast_warning(self):
        values, scales = _random_table(8)
        harness = _LoaderHarness(_tp_embedding(8), 1)
        with self.assertNoLogs(level="WARNING"):
            self._load(harness, 0, values, scales)

    def test_tp_rank_keeps_only_its_rows(self):
        torch.manual_seed(3)
        vocab, num_shards = 16, 2
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab, tp_rank=1, tp_size=2), num_shards)
        for shard in range(num_shards):
            rows_slice = slice(shard * 8, (shard + 1) * 8)
            self._load(harness, shard, values[rows_slice], scales[rows_slice])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(emb.weight.data.view(torch.uint8), values[8:].view(torch.uint8))
        )
        self.assertTrue(torch.equal(emb.weight_scale, scales[8:]))

    def test_short_last_shard_is_loaded_partially(self):
        torch.manual_seed(4)
        vocab, num_shards = 10, 4  # shard rows are ceil(10 / 4) = 3, last has 1
        values, scales = _random_table(vocab)
        harness = _LoaderHarness(_tp_embedding(vocab), num_shards)
        for shard, (start, end) in enumerate([(0, 3), (3, 6), (6, 9), (9, 10)]):
            self._load(harness, shard, values[start:end], scales[start:end])
        emb = harness.ple.ngram_embedding
        self.assertTrue(
            torch.equal(
                emb.weight.data[:vocab].view(torch.uint8), values.view(torch.uint8)
            )
        )
        self.assertTrue(torch.equal(emb.weight_scale[:vocab], scales))


if __name__ == "__main__":
    unittest.main()
